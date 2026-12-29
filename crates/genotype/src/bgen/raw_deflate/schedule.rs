//! Order nvCOMP descriptors by compressed length without reordering logical variants.

use super::{BgenError, MEMBER_METADATA_VALUE_COUNT};

const MINIMUM_SCHEDULE_ROWS: usize = 1_024;
const LENGTH_BINS: usize = 8_192;
const CANDIDATE_SLOTS: usize = 32_768;

/// Storage stays with the slab in the session pool across batches.
#[derive(Debug, Default)]
pub(super) struct MemberSchedule {
    pub(super) rows: Vec<[u32; 4]>,
    scratch: Vec<u32>,
}

impl MemberSchedule {
    pub(super) fn build(&mut self, metadata: &[u32], slab: &[u8]) -> Result<(), BgenError> {
        let (members, remainder) = metadata.as_chunks::<MEMBER_METADATA_VALUE_COUNT>();
        debug_assert_eq!(remainder, []);
        self.rows.clear();
        if members.len() < MINIMUM_SCHEDULE_ROWS {
            return Ok(());
        }
        let count = u32::try_from(members.len())
            .map_err(|_| BgenError::Range("Raw-DEFLATE schedule exceeds uint32 indices.".to_string()))?;
        self.rows
            .try_reserve_exact(members.len())
            .map_err(|source| BgenError::Range(format!("Could not reserve raw-DEFLATE schedule: {source}.")))?;
        self.scratch.clear();
        self.scratch.try_reserve_exact(LENGTH_BINS + CANDIDATE_SLOTS).map_err(|source| {
            BgenError::Range(format!("Could not reserve raw-DEFLATE scheduling scratch: {source}."))
        })?;
        self.scratch.resize(LENGTH_BINS + CANDIDATE_SLOTS, 0);
        let (histogram, candidates) = self.scratch.split_at_mut(LENGTH_BINS);

        // A direct-mapped table only nominates a candidate. Different rows can
        // share both the checksum and the length. Compare the entire payload,
        // excluding any alignment bytes left over from a pooled allocation.
        for (logical, &[offset, length, checksum]) in (0..count).zip(members) {
            let key = checksum ^ length.rotate_left(16);
            let slot = host_index(key.wrapping_mul(0x9E37_79B9) >> (u32::BITS - CANDIDATE_SLOTS.ilog2()));
            let previous = candidates[slot].checked_sub(1);
            if let Some(previous) = previous {
                let [other_offset, other_length, other_checksum] = members[host_index(previous)];
                if other_length == length
                    && other_checksum == checksum
                    && member_bytes(slab, other_offset, length) == member_bytes(slab, offset, length)
                {
                    self.rows.push([0, 0, checksum, previous]);
                    continue;
                }
            }
            candidates[slot] = logical + 1;
            histogram[length_bin(length)] += 1;
            self.rows.push([0, 0, checksum, logical]);
        }

        // Prefix sums run backwards so long members launch first. The final
        // bin groups oversized members without allocating by file-supplied size.
        let mut next = 0;
        for cursor in histogram.iter_mut().rev() {
            let frequency = *cursor;
            *cursor = next;
            next += frequency;
        }

        // A repeat always points directly to an earlier canonical member.
        // Its slot has already been assigned. Unused physical slots stay zero.
        for (logical, &[offset, length, _]) in members.iter().enumerate() {
            let canonical = host_index(self.rows[logical][3]);
            if canonical != logical {
                self.rows[logical][3] = self.rows[canonical][3];
                continue;
            }
            let cursor = &mut histogram[length_bin(length)];
            let physical = host_index(*cursor);
            self.rows[physical][0] = offset;
            self.rows[physical][1] = length;
            self.rows[logical][3] = *cursor;
            *cursor += 1;
        }
        Ok(())
    }
}

fn host_index(value: u32) -> usize {
    usize::try_from(value).expect("uint32 BGEN indices must fit usize")
}

fn length_bin(length: u32) -> usize {
    host_index(length).min(LENGTH_BINS - 1)
}

fn member_bytes(slab: &[u8], offset: u32, length: u32) -> &[u8] {
    // The packer has already checked offset + length against the slab.
    let start = host_index(offset);
    &slab[start..start + host_index(length)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_checks_every_payload_byte_and_retains_logical_checksums() {
        // Offsets 0 and 8 contain identical members with different alignment
        // padding. Offset 4 collides on both length and checksum but differs
        // in its final payload byte. Offset 12 has a different checksum.
        let slab = [9, 8, 7, 0, 9, 8, 6, 0, 9, 8, 7, 1, 9, 8, 7, 0, 1, 2, 3, 4];
        let mut metadata = vec![[0, 3, 42]; MINIMUM_SCHEDULE_ROWS];
        metadata[1] = [8, 3, 42];
        metadata[2] = [4, 3, 42];
        metadata[3] = [12, 3, 43];
        metadata[4] = [16, 4, 21];
        metadata[5..].fill([4, 3, 42]);
        let mut schedule = MemberSchedule::default();
        schedule.build(metadata.as_flattened(), &slab).unwrap();

        assert_eq!(schedule.rows[0], [16, 4, 42, 1]);
        assert_eq!(schedule.rows[1], [0, 3, 42, 1]);
        assert_eq!(schedule.rows[2], [4, 3, 42, 2]);
        assert_eq!(schedule.rows[3], [12, 3, 43, 3]);
        assert_eq!(schedule.rows[4], [0, 0, 21, 0]);
        assert!(schedule.rows[5..].iter().all(|row| *row == [0, 0, 42, 2]));
    }

    #[test]
    fn pooled_schedule_clears_inactive_slots_across_short_and_repeated_batches() {
        let mut schedule = MemberSchedule::default();
        let mut metadata = vec![[0, 1, 7]; MINIMUM_SCHEDULE_ROWS * 2];
        let slab = [7, 8, 9];
        metadata[1] = [1, 2, 8];
        schedule.build(metadata.as_flattened(), &slab).unwrap();
        let allocation = schedule.rows.as_ptr();
        assert_eq!(schedule.rows[0], [1, 2, 7, 1]);
        schedule.build(&metadata[0], &slab).unwrap();
        assert_eq!(schedule.rows, Vec::<[u32; 4]>::new());

        metadata.truncate(MINIMUM_SCHEDULE_ROWS);
        metadata.fill([0, 1, 7]);
        schedule.build(metadata.as_flattened(), &slab).unwrap();
        assert_eq!(schedule.rows.as_ptr(), allocation);
        assert_eq!(schedule.rows.len(), MINIMUM_SCHEDULE_ROWS);
        assert_eq!(schedule.rows[0], [0, 1, 7, 0]);
        assert!(schedule.rows[1..].iter().all(|row| *row == [0, 0, 7, 0]));
    }

    #[test]
    fn oversized_members_share_a_bounded_bin_and_indices_exceed_u16() {
        assert_eq!(length_bin(u32::MAX), LENGTH_BINS - 1);
        let oversized = LENGTH_BINS + 3;
        let mut slab = vec![0; oversized + 1];
        let mut metadata = Vec::new();
        metadata.push([0, u32::try_from(oversized).unwrap(), 42]);
        for row in 1..=65_536_u32 {
            let offset = u32::try_from(slab.len()).unwrap();
            slab.extend_from_slice(&row.to_ne_bytes());
            metadata.push([offset, 4, 43]);
        }
        let mut schedule = MemberSchedule::default();
        schedule.build(metadata.as_flattened(), &slab).unwrap();
        assert_eq!(schedule.rows[0], [0, u32::try_from(oversized).unwrap(), 42, 0]);
        assert_eq!(schedule.rows[65_536][3], 65_536);
        for (logical, row) in metadata.iter().enumerate() {
            assert_eq!(&schedule.rows[logical][..3], row);
        }
    }
}
