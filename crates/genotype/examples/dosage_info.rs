//! Stream native QT dosage INFO before association testing.
//!
//! Build with `cargo build --locked --release -p g-genotype --example dosage_info`.
//! Run `env -u HOME -u XDG_CACHE_HOME dosage_info <input.bgen>` with increasing
//! zero-based sample indices on stdin, one decimal integer per LF-terminated
//! line. Each headerless TSV row reports a zero-based physical variant index,
//! observed N and INFO (or NA). Consume the stream only after successful exit.

use std::env;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::process::ExitCode;

use g_genotype::{BgenReaderCore, ChunkStatisticsPolicy, GenotypeBatchPayload, VariantMajorFormat};

const INVALID_SELECTION: &str = "Expected increasing, zero-based sample indices, one per line.";
const WRITE_FAILURE: &str = "Cannot write dosage INFO.";

fn read_indices(mut input: impl BufRead, sample_count: usize) -> Result<Vec<usize>, &'static str> {
    let mut indices = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        // The BGEN sample count is u32, so ten digits and LF suffice.
        if input.by_ref().take(11).read_line(&mut line).map_err(|_| INVALID_SELECTION)? == 0 {
            break;
        }
        let text = line.strip_suffix('\n').ok_or(INVALID_SELECTION)?;
        if !text.as_bytes().iter().all(u8::is_ascii_digit) || (text.len() > 1 && text.starts_with('0')) {
            return Err(INVALID_SELECTION);
        }
        let index = text.parse::<usize>().map_err(|_| INVALID_SELECTION)?;
        if index >= sample_count || indices.last().is_some_and(|&previous| index <= previous) {
            return Err(INVALID_SELECTION);
        }
        indices.push(index);
    }
    if indices.is_empty() {
        return Err(INVALID_SELECTION);
    }
    Ok(indices)
}

fn scan(path: &Path, input: impl BufRead, mut output: impl Write) -> Result<(), &'static str> {
    let reader = BgenReaderCore::open(path).map_err(|_| "Cannot open or index BGEN.")?;
    if reader.sample_count() == 0 || reader.variant_count() == 0 {
        return Err("BGEN must contain samples and variants.");
    }
    let indices = read_indices(input, reader.sample_count())?;
    // Validate even the calls outside the selection, accepting both packed8 and dosage encodings.
    reader.packed8_compatibility_with_cache().map_err(|_| "BGEN probability validation failed.")?;
    let session = reader.read_session(&indices).map_err(|_| "Cannot start BGEN read session.")?;
    let policy =
        ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: false, collect_sparse_candidate_mask: false };
    // Allow 64 MiB of decoded dosage at the widest precision, or one row if larger.
    let batch_size = (64 * 1024 * 1024 / size_of::<f64>() / indices.len()).clamp(1, 1024);
    for start in (0..reader.variant_count()).step_by(batch_size) {
        let stop = (start + batch_size).min(reader.variant_count());
        let batch = session
            .decode_variant_major_batch_with_format(start, stop, stop - start, VariantMajorFormat::LinearScore, policy)
            .map_err(|_| "Cannot decode BGEN dosage statistics.")?;
        let GenotypeBatchPayload::Decoded { statistics, .. } = batch.payload else {
            return Err("Expected host-decoded BGEN dosage statistics.");
        };
        let information = statistics.output.info_score;
        for offset in 0..stop - start {
            let ordinal = start + offset;
            let count = statistics.output.observation_count[offset];
            if information.validity_bytes[offset >> 3] & (1 << (offset & 7)) == 0 {
                writeln!(output, "{ordinal}\t{count}\tNA")
            } else {
                // Display the stored value exactly as a binary64 consumer will read it.
                let value = f64::from(information.values[offset]);
                writeln!(output, "{ordinal}\t{count}\t{value}")
            }
            .map_err(|_| WRITE_FAILURE)?;
        }
    }
    session.finish().map_err(|_| "BGEN changed during decoding.")?;
    output.flush().map_err(|_| WRITE_FAILURE)
}

fn run() -> Result<(), &'static str> {
    let mut arguments = env::args_os().skip(1);
    let (Some(path), None) = (arguments.next(), arguments.next()) else {
        return Err("Usage: dosage_info <input.bgen>");
    };
    for variable in ["XDG_CACHE_HOME", "HOME"] {
        if env::var_os(variable).is_some_and(|value| !value.is_empty()) {
            return Err("Unset HOME and XDG_CACHE_HOME to require an uncached BGEN scan.");
        }
    }
    scan(Path::new(&path), io::stdin().lock(), io::BufWriter::new(io::stdout().lock()))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn requires_complete_canonical_indices_in_physical_order() {
        assert_eq!(read_indices(&b"0\n2\n3\n"[..], 4), Ok(vec![0, 2, 3]));
        for input in [
            "",
            "\n",
            "1",
            "1\n2",
            "0\r\n",
            "0\n\n",
            "00\n",
            "+0\n",
            "-1\n",
            " 1\n",
            "1 \n",
            "4\n",
            "2\n1\n",
            "3\n3\n",
            "12345678901\n",
        ] {
            assert_eq!(read_indices(input.as_bytes(), 4), Err(INVALID_SELECTION));
        }
    }

    fn append_variant(bytes: &mut Vec<u8>, descriptors: [u8; 4], pairs: [u8; 8]) {
        bytes.extend_from_slice(b"\x00\x00\x06\x00secret\x02\x0022");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(b"\x01\x00\x00\x00A\x01\x00\x00\x00G");
        bytes.extend_from_slice(&22_u32.to_le_bytes());
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&[2, 0, 2, 2]);
        bytes.extend_from_slice(&descriptors);
        bytes.extend_from_slice(&[0, 8]);
        bytes.extend_from_slice(&pairs);
    }

    fn scan_fixture(bytes: &[u8], output: &mut Vec<u8>) -> Result<(), &'static str> {
        let path = env::temp_dir().join(format!("g-dosage-info-{}.bgen", std::process::id()));
        let mut file = fs::File::create_new(&path).expect("create fixture");
        file.write_all(bytes).expect("write fixture");
        drop(file);
        let result = scan(&path, &b"0\n2\n3\n"[..], output);
        fs::remove_file(path).expect("remove fixture");
        result
    }

    #[test]
    fn reports_selected_calls_and_rejects_corruption_even_outside_the_mask() {
        // Uncompressed Layout 2, four physical samples. Skip index one on all sites.
        let mut bytes = [20_u32, 20, 4, 4, u32::from_le_bytes(*b"bgen"), 8]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        append_variant(&mut bytes, [2, 2, 2, 130], [255, 0, 0, 0, 0, 255, 0, 0]);
        append_variant(&mut bytes, [2; 4], [255, 0, 0, 0, 255, 0, 255, 0]);
        append_variant(&mut bytes, [130, 2, 130, 130], [0; 8]);
        append_variant(&mut bytes, [2; 4], [0, 255, 0, 0, 0, 255, 0, 255]);
        let mut output = Vec::new();
        assert_eq!(scan_fixture(&bytes, &mut output), Ok(()));
        assert_eq!(output, b"0\t2\t0.6666666865348816\n1\t3\tNA\n2\t0\tNA\n3\t3\t0\n");

        bytes[8..12].copy_from_slice(&5_u32.to_le_bytes());
        append_variant(&mut bytes, [2; 4], [0, 0, 255, 1, 0, 0, 0, 0]);
        output.clear();
        assert_eq!(scan_fixture(&bytes, &mut output), Err("BGEN probability validation failed."));
        assert!(output.is_empty());
    }
}
